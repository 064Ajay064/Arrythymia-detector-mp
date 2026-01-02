


// Simple mock for toast
const toast = {
    success: (msg: string) => console.log('✅ ' + msg),
    error: (msg: string) => console.error('❌ ' + msg),
    info: (msg: string) => console.log('ℹ️ ' + msg),
    warning: (msg: string) => console.warn('⚠️ ' + msg),
}

const Toaster = ({ ...props }) => {
    return (
        <div {...props} style={{ position: 'fixed', top: 0, right: 0, padding: 10, visibility: 'hidden' }}>
            {/* Placeholder for real toaster */}
        </div>
    )
}

export { Toaster, toast }
